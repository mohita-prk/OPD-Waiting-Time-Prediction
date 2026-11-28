"""Live accuracy: how good are the predictions the API actually made, judged by real outcomes?

``live_metrics`` is the V3 summary (unchanged). ``v4_monitor`` / ``v4_monitor_report`` are the V4 monitor (plan S6): metrics
per model version, calibration group and unit, and typed alerts.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from opd.calibration.mondrian import POOLED_GROUP, clinic_group, v4_calibration_config
from opd.calibration.shrinkage import clinic_unit
from opd.serving.store import Store, parse_iso


def live_metrics(store: Store, cfg: dict) -> dict:
    """Coverage, MAE, bias and underestimation over every prediction that has a recorded outcome."""
    counts = store.counts()
    minimum = cfg["serving"]["min_feedback_for_metrics"]
    margin = cfg["evaluation"]["underestimate_margin_min"]
    result: dict = {"n_predictions": counts["predictions"], "n_feedback": counts["outcomes"],
                    "min_feedback_for_metrics": minimum}
    if counts["outcomes"] == 0:
        return {**result, "status": "no_feedback"}

    joined = store.joined_outcomes()
    y = joined["actual_wait_min"].to_numpy(dtype=float)
    estimate = joined["estimate"].to_numpy(dtype=float)
    inside = (y >= joined["p10"].to_numpy()) & (y <= joined["p90"].to_numpy())
    result.update({
        "mae": float(np.mean(np.abs(estimate - y))),
        "bias": float(np.mean(estimate - y)),
        "coverage": float(np.mean(inside)),
        "mean_range_width_min": float(np.mean(joined["p90"] - joined["p10"])),
        "underestimation_rate": float(np.mean(estimate < y - margin)),
        "wing_mae": {wing: float(np.mean(np.abs(g["estimate"] - g["actual_wait_min"])))
                     for wing, g in joined.groupby("wing")},
    })
    if counts["outcomes"] < minimum:
        result["status"] = "collecting"
    else:
        floor = cfg["retraining"]["min_coverage"]
        result["status"] = "coverage_alert" if result["coverage"] < floor else "ok"
    return result


# ======================================================================================================== V4 monitor
# Plan S6. Metrics are computed per (model version, arm, serving path) and, inside each of those, per calibration group
# (department|wing) and per unit (site|wing|department), over the last ``live_window_outcomes`` outcomes. A model version
# is never mixed with another: the first level of every slice is the version. Thresholds come from config/v4/serving.yaml;
# the constants below are the ones that file does not hold (documented here, never edited into the config).
MIN_SLICE_N = 30                 # a slice with fewer outcomes is 'insufficient evidence' and never alerts (feedback rate excepted)
MIN_SERVED_FOR_FEEDBACK_RATE = 30  # a feedback rate over fewer served predictions is not judged (same size as MIN_SLICE_N)
ACI_STUCK_MIN_HITS = 5           # alpha_t at a bound AND clipped at least this many times = 'stuck at the bound'
MONITOR_ROW_CAP = 20000          # newest predictions read from the log (bounds the cost of one /monitor call)
EPS = 1e-9                       # float tolerance so a rate computed as 0.7 - 1e-17 still counts as exactly 0.7
INSUFFICIENT = "insufficient evidence"

COVERAGE_LOW = "coverage_low"
GROUP_COVERAGE_LOW = "group_coverage_low"
BIAS_HIGH = "bias_high"
UNDERESTIMATION_UP = "underestimation_up"
FEEDBACK_RATE_LOW = "feedback_rate_low"
ACI_STUCK = "aci_stuck_at_bound"
STALE_MODEL = "stale_model"
ALERT_CODES = (COVERAGE_LOW, GROUP_COVERAGE_LOW, BIAS_HIGH, UNDERESTIMATION_UP, FEEDBACK_RATE_LOW, ACI_STUCK, STALE_MODEL)
ARM_CHAMPION, ARM_CHALLENGER = "champion", "challenger"
FALLBACK_KIND = "glm_fallback"

AciLookup = Callable[[str, list[str]], dict[str, tuple[float, int]]]


def monitor_thresholds(serving: dict) -> dict:
    """The alert thresholds, read from the (V4) serving config."""
    return {
        "window_outcomes": int(serving["live_window_outcomes"]),
        "coverage_floor": float(serving["alert_coverage_floor"]),
        "group_coverage_floor": float(serving["alert_group_coverage_floor"]),
        "group_min_n": int(serving["alert_group_min_n"]),
        "median_log_ratio": float(serving["alert_median_log_ratio"]),
        "underestimate_rate_increase": float(serving["alert_underestimate_rate_increase"]),
        "feedback_rate_floor": float(serving["alert_feedback_rate_floor"]),
        "max_model_age_days": float(serving["max_model_age_days"]),
        "min_slice_n": MIN_SLICE_N,
    }


def _state_version(version: str, path: str) -> str:
    """The key under which the pipeline keeps a version's scores and ACI state (``ServingPipeline._state_version``)."""
    return f"{version[:28]}:fb" if path == "fallback" else version


def _prepare(rows: pd.DataFrame, margin: float, default_site: str) -> pd.DataFrame:
    """Add arm, serving path, group, unit and the per-row quantities."""
    frame = rows.copy()
    parsed = [json.loads(text) if isinstance(text, str) else {} for text in frame["inputs"]]
    frame["arm"] = [((p.get("v4_output") or {}).get("arm") or ARM_CHAMPION) for p in parsed]
    frame["path"] = np.where(frame["model_kind"] == FALLBACK_KIND, "fallback", "primary")
    frame["group"] = [clinic_group(p.get("department", "?"), w) for p, w in zip(parsed, frame["wing"], strict=True)]
    frame["unit"] = [clinic_unit(p.get("site"), w, p.get("department", "?"), default_site)
                     for p, w in zip(parsed, frame["wing"], strict=True)]
    actual = frame["actual_wait_min"].to_numpy(dtype=float)
    estimate = frame["estimate"].to_numpy(dtype=float)
    frame["inside"] = (actual >= frame["p10"].to_numpy(dtype=float)) & (actual <= frame["p90"].to_numpy(dtype=float))
    with np.errstate(invalid="ignore"):                       # rows without an outcome have NaN here and are never used
        frame["log_ratio"] = np.log((np.maximum(estimate, 0.0) + 1.0) / (np.maximum(actual, 0.0) + 1.0))
        frame["under"] = estimate < actual - margin
    return frame


def _stats(frame: pd.DataFrame) -> dict:
    n = int(len(frame))
    if n < MIN_SLICE_N:
        return {"n": n, "status": INSUFFICIENT, "coverage": None, "median_log_ratio": None, "underestimation_rate": None}
    return {"n": n, "status": "ok", "coverage": float(frame["inside"].mean()),
            "median_log_ratio": float(frame["log_ratio"].median()), "underestimation_rate": float(frame["under"].mean())}


def _alert(code: str, slice_: dict, n: int, value: float | None, threshold: float, message: str) -> dict:
    return {"code": code, "slice": slice_, "n": int(n), "value": None if value is None else float(value),
            "threshold": float(threshold), "message": message}


def _at_bound(alpha_t: float, bounds: dict) -> bool:
    return alpha_t <= float(bounds["alpha_t_min"]) + EPS or alpha_t >= float(bounds["alpha_t_max"]) - EPS


def _recent(frame: pd.DataFrame, by: str, count: int | None = None) -> pd.DataFrame:
    """Newest first (ties broken by the other time column, then the id, so the order is the same on every run)."""
    other = "created_at" if by == "outcome_at" else "outcome_at"
    ordered = frame.sort_values([by, other, "request_id"], ascending=False, kind="mergesort")
    return ordered if count is None else ordered.head(count)


def _aci_info(alpha_t: float, hits: int, bounds: dict) -> dict:
    return {"alpha_t": alpha_t, "bound_hits": int(hits), "at_bound": _at_bound(alpha_t, bounds)}


def _version_entry(frame: pd.DataFrame, key: tuple[str, str, str], th: dict, bounds: dict, aci: AciLookup | None,
                   alerts: list[dict]) -> dict:
    version, arm, path = key
    window = th["window_outcomes"]
    slice_ = {"model_version": version, "arm": arm, "path": path, "level": "version", "key": None}
    answered = _recent(frame[frame["actual_wait_min"].notna()], "outcome_at")
    current, previous = answered.head(window), answered.iloc[window:2 * window]
    served = _recent(frame, "created_at", window)
    n_served = int(len(served))
    n_with_outcome = int(served["actual_wait_min"].notna().sum())
    feedback_rate = n_with_outcome / n_served if n_served else None
    stats = _stats(current)
    entry = {"model_version": version, "arm": arm, "path": path, **stats, "window_outcomes": window,
             "n_served": n_served, "n_with_outcome": n_with_outcome,
             "feedback_rate": feedback_rate, "previous_underestimation_rate": None, "aci": None,
             "groups": [], "units": []}

    # feedback rate: judged on the served-prediction window whatever the outcome count (outcomes may be exactly what is missing)
    if (feedback_rate is not None and n_served >= MIN_SERVED_FOR_FEEDBACK_RATE
            and feedback_rate < th["feedback_rate_floor"] - EPS):
        alerts.append(_alert(FEEDBACK_RATE_LOW, slice_, n_served, feedback_rate, th["feedback_rate_floor"],
                             f"only {n_with_outcome} of the last {n_served} predictions have an outcome"))

    if stats["status"] == "ok":
        if stats["coverage"] < th["coverage_floor"] - EPS:
            alerts.append(_alert(COVERAGE_LOW, slice_, stats["n"], stats["coverage"], th["coverage_floor"],
                                 "the 80% range covers fewer outcomes than the floor"))
        if abs(stats["median_log_ratio"]) > th["median_log_ratio"] + EPS:
            alerts.append(_alert(BIAS_HIGH, slice_, stats["n"], stats["median_log_ratio"], th["median_log_ratio"],
                                 "median log((estimate+1)/(actual+1)) is outside the allowed band"))
        if len(previous) == window and len(previous) >= MIN_SLICE_N:      # 'the previous window of the same size'
            before = float(previous["under"].mean())
            entry["previous_underestimation_rate"] = before
            if stats["underestimation_rate"] - before >= th["underestimate_rate_increase"] - EPS:
                alerts.append(_alert(UNDERESTIMATION_UP, slice_, stats["n"], stats["underestimation_rate"] - before,
                                     th["underestimate_rate_increase"],
                                     f"under-estimation rate rose from {before:.3f} to {stats['underestimation_rate']:.3f}"))

    group_names = sorted(current["group"].unique())
    state = aci(_state_version(version, path), [*group_names, POOLED_GROUP]) if (aci and len(current)) else {}
    if POOLED_GROUP in state:
        entry["aci"] = _aci_info(*state[POOLED_GROUP], bounds)
        if (stats["status"] == "ok" and entry["aci"]["at_bound"] and entry["aci"]["bound_hits"] >= ACI_STUCK_MIN_HITS):
            alerts.append(_alert(ACI_STUCK, slice_, stats["n"], entry["aci"]["alpha_t"], ACI_STUCK_MIN_HITS,
                                 f"pooled alpha_t sits at a bound after {entry['aci']['bound_hits']} clipped updates"))

    for name, part in sorted(current.groupby("group"), key=lambda kv: (-len(kv[1]), kv[0])):
        group_stats = _stats(part)
        group_slice = {**slice_, "level": "group", "key": name}
        group_entry = {"group": name, **group_stats, "aci": _aci_info(*state[name], bounds) if name in state else None}
        entry["groups"].append(group_entry)
        if group_stats["status"] != "ok":
            continue
        if group_stats["n"] >= th["group_min_n"] and group_stats["coverage"] < th["group_coverage_floor"] - EPS:
            alerts.append(_alert(GROUP_COVERAGE_LOW, group_slice, group_stats["n"], group_stats["coverage"],
                                 th["group_coverage_floor"], f"coverage of group {name} is below the group floor"))
        if abs(group_stats["median_log_ratio"]) > th["median_log_ratio"] + EPS:
            alerts.append(_alert(BIAS_HIGH, group_slice, group_stats["n"], group_stats["median_log_ratio"],
                                 th["median_log_ratio"], f"median log ratio of group {name} is outside the allowed band"))
        aci_info = group_entry["aci"]
        if aci_info and aci_info["at_bound"] and aci_info["bound_hits"] >= ACI_STUCK_MIN_HITS:
            alerts.append(_alert(ACI_STUCK, group_slice, group_stats["n"], aci_info["alpha_t"], ACI_STUCK_MIN_HITS,
                                 f"alpha_t of group {name} sits at a bound"))

    for name, part in sorted(current.groupby("unit"), key=lambda kv: (-len(kv[1]), kv[0])):
        unit_stats = _stats(part)
        entry["units"].append({"unit": name, **unit_stats})
        if unit_stats["status"] == "ok" and abs(unit_stats["median_log_ratio"]) > th["median_log_ratio"] + EPS:
            alerts.append(_alert(BIAS_HIGH, {**slice_, "level": "unit", "key": name}, unit_stats["n"],
                                 unit_stats["median_log_ratio"], th["median_log_ratio"],
                                 f"median log ratio of unit {name} is outside the allowed band"))
    return entry


def _model_entries(model_created_at: dict[str, str] | None, now: datetime, max_age_days: float,
                   alerts: list[dict]) -> list[dict]:
    entries = []
    for version, created in sorted((model_created_at or {}).items()):
        age = (now - parse_iso(created)).total_seconds() / 86400.0
        stale = age > max_age_days
        entries.append({"model_version": version, "created_at": created, "age_days": round(age, 2), "stale": stale})
        if stale:   # a fact about the model, not a statistic of outcomes: it needs no minimum n
            slice_ = {"model_version": version, "arm": None, "path": None, "level": "model", "key": None}
            alerts.append(_alert(STALE_MODEL, slice_, 0, age, max_age_days,
                                 f"model is {age:.0f} days old (limit {max_age_days:g})"))
    return entries


def v4_monitor_report(rows: pd.DataFrame, cfg: dict, *, model_created_at: dict[str, str] | None = None,
                      now: datetime | None = None, aci: AciLookup | None = None) -> dict:
    """V4 live metrics and typed alerts from joined prediction/outcome rows (see ``Store.monitor_rows``).

    ``rows`` needs: request_id, created_at (prediction), inputs (JSON text), wing, p10, p90, estimate, model_version,
    model_kind, actual_wait_min (NaN when no outcome yet), outcome_at. ``aci(state_version, groups)`` returns
    ``{group: (alpha_t, bound_hits)}``; None skips the ACI checks. No identifiers or free text appear in the result.
    """
    serving = cfg["serving"]
    th = monitor_thresholds(serving)
    bounds = v4_calibration_config()["aci"]
    now = now or datetime.now(UTC)
    alerts: list[dict] = []
    report: dict = {"profile": "v4", "generated_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "thresholds": th,
                    "versions": [], "models": [], "alerts": alerts}
    if len(rows):
        frame = _prepare(rows, float(cfg["evaluation"]["underestimate_margin_min"]),
                         serving.get("default_site", "default"))
        for key, part in sorted(frame.groupby(["model_version", "arm", "path"]), key=lambda kv: kv[0]):
            report["versions"].append(_version_entry(part, key, th, bounds, aci, alerts))
    report["models"] = _model_entries(model_created_at, now, th["max_model_age_days"], alerts)
    return report


def v4_monitor(store: Store, cfg: dict, *, model_created_at: dict[str, str] | None = None,
               now: datetime | None = None) -> dict:
    """``v4_monitor_report`` over the database: the newest ``MONITOR_ROW_CAP`` predictions and their outcomes."""
    def lookup(state_version: str, groups: list[str]) -> dict[str, tuple[float, int]]:
        levels = store.v4_alpha_state(state_version, groups, float(cfg["serving"]["alpha"]))
        hits = store.v4_bound_hits(state_version, groups)
        return {g: (levels[g], hits[g]) for g in groups}

    return v4_monitor_report(store.monitor_rows(MONITOR_ROW_CAP), cfg, model_created_at=model_created_at, now=now,
                             aci=lookup)
