"""Monitoring block of the hospital interface: drift, segments, performance, champion vs challenger, operations, verdict.

Every number comes from an existing function: ``monitoring.drift`` (PSI, KS, chi-squared), ``evaluation.significance``
(day-block bootstrap, ``compare``), ``evaluation.gates.evaluate_promotion`` and ``monitoring.retrain_policy.should_retrain``.
Thresholds come from the loaded ``cfg`` (config/data.yaml) and ``config/lab.yaml``; this module adds none. The verdict
paragraph is generated from those numbers only. Nothing here writes anywhere: the decision record is returned, never stored.

The monitored frame has the champion's ``estimate``/``p10``/``p50``/``p90`` and the challenger's ``ch_estimate``/``ch_p10``/
``ch_p50``/``ch_p90`` for the SAME rows, plus ``actual``. A model without a headline ``estimate`` (the backtest's plain
GBM) is judged on its median, as everywhere else in the project (``significance.point_forecast``).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from opd.data.schema import TARGET
from opd.evaluation import significance
from opd.evaluation.gates import evaluate_promotion
from opd.lab.config import load_lab_config
from opd.lab.generate import generate
from opd.lab.panel import _earlier_counts
from opd.lab.session import LabSession
from opd.lab.simulate import TypicalQueue, build_world
from opd.monitoring.drift import calculate_psi, drift_report, status_for
from opd.monitoring.retrain_policy import should_retrain
from opd.serving.pipeline import ServingPipeline

FEATURE_COLUMNS = ("patients_ahead", "doctors_on_duty", "arrival_hour", "avg_consult_min", "lab_tests_pending", "distance_km")
CHALLENGER_COLUMNS = ("ch_p10", "ch_p50", "ch_p90", "ch_estimate")
BACKTEST_COLUMNS = ("record_id", "date", "wing", "department", "patients_ahead", "doctors_on_duty", "actual", "p10", "p50",
                    "p90", "estimate")


CHECK_TEXT = {"mae_improvement": "the MAE is not low enough", "no_wing_mae_regression": "a wing got worse",
              "no_department_mae_regression": "a department got worse",
              "underestimation": "more patients are told too short", "coverage_in_band": "the range coverage is outside its band",
              "mae_ci": "the bootstrap interval does not show a gain"}


class ChallengerUnavailable(RuntimeError):
    """The challenger model directory is missing or does not load: the champion/challenger comparison cannot run."""


# ------------------------------------------------------------------------------------------------------ json safety
def clean(value: object) -> object:
    """A JSON-safe copy: numpy numbers to Python, NaN and infinity to None, tuples to lists."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [clean(v) for v in value]
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        return float(value) if math.isfinite(float(value)) else None
    return value


def _num(value: object, digits: int | None = None) -> float | None:
    if value is None or not math.isfinite(float(value)):
        return None
    return round(float(value), digits) if digits is not None else float(value)


# ------------------------------------------------------------------------------------------------------- the frames
def real_frame(backtest: pd.DataFrame, reference: pd.DataFrame | None, champion: str, challenger: str,
               source: str) -> pd.DataFrame:
    """The monitored frame of the stored out-of-time backtest: the rows both candidates scored (matched by record_id),
    with the other model inputs taken from the reference rows when the history is available. Needs no scoring.
    Raises ``ValueError`` (readable) when a candidate or the needed columns are missing."""
    missing = sorted({"candidate", *BACKTEST_COLUMNS} - set(backtest.columns))
    if missing:
        raise ValueError(f"the backtest file lacks column(s): {', '.join(missing)}")
    a = backtest[backtest["candidate"] == champion]
    b = backtest[backtest["candidate"] == challenger]
    if a.empty or b.empty:
        raise ValueError(f"the backtest file has no rows for candidate {champion if a.empty else challenger!r}")
    frame = a[list(BACKTEST_COLUMNS)].merge(
        b[["record_id", "p10", "p50", "p90", "estimate"]].rename(columns=dict(zip(
            ("p10", "p50", "p90", "estimate"), CHALLENGER_COLUMNS, strict=True))), on="record_id", how="inner")
    if frame.empty:
        raise ValueError(f"candidates {champion!r} and {challenger!r} share no scored rows")
    if reference is not None:
        extra = [c for c in FEATURE_COLUMNS if c in reference.columns and c not in frame.columns]
        if extra:
            frame = frame.merge(reference[["record_id", *extra]].drop_duplicates("record_id"), on="record_id", how="left")
    frame = frame.sort_values(["date", "record_id"], kind="stable", ignore_index=True)
    frame["source"] = source
    return frame


def early_reference(reference: pd.DataFrame | None, months: list[int]) -> pd.DataFrame | None:
    """The reference rows dated in the early ``months`` (a period before every monitored row of the real backtest)."""
    if reference is None or reference.empty:
        return None
    rows = reference[pd.to_datetime(reference["date"]).dt.month.isin([int(m) for m in months])]
    return rows if len(rows) else None


def random_frame(controls: dict, lab_cfg: dict) -> tuple[pd.DataFrame, list[str]]:
    """Generate ``controls`` (the 8 controls of /lab/random) and name the truth ``actual``. Raises ``ValueError``."""
    frame, warnings = generate(controls, lab_cfg=lab_cfg)
    return frame.rename(columns={TARGET: "actual"}), warnings


def simulate_frame(params: dict, lab_cfg: dict) -> tuple[pd.DataFrame, list[str]]:
    """The forecast days of a simulated hospital as the model sees them (the TYPICAL queue of the history instead of the
    true one), with the true wait as ``actual``. ``params`` are validated ``simulate.validate_params`` values."""
    world = build_world(params, lab_cfg)
    typical = TypicalQueue(world.history)
    frame = pd.concat([typical.requests(day) for day in world.days], ignore_index=True)
    return frame.rename(columns={TARGET: "actual"}), world.warnings


# ------------------------------------------------------------------------------------------------------- scoring
def open_challenger(pipeline: ServingPipeline, directory: Path | None) -> LabSession:
    """A second isolated lab session on the challenger model directory. Raises ``ChallengerUnavailable`` (with a message
    that names no path) when the directory is missing or the model does not load."""
    if directory is None or not Path(directory).is_dir():
        raise ChallengerUnavailable("No challenger model directory was found (config serving.shadow_dir / models/challenger); "
                                    "the champion/challenger comparison needs one.")
    child = ServingPipeline(pipeline.cfg, None, Path(directory))
    child.load()
    if child.loaded is None:
        raise ChallengerUnavailable("The challenger model directory exists but its model could not be loaded.")
    return LabSession(child)


def score_rows(session: LabSession, frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """``(scored, errors)``: every row predicted on its own; a row whose prediction raises is dropped and counted, so one
    bad row never stops the run. The scored rows keep the index of ``frame``."""
    parts, errors = [], 0
    for index in frame.index:
        try:
            parts.append(session.score(frame.loc[[index]]))
        except Exception:  # noqa: BLE001 - counted as an operational error, not hidden: it feeds error_rate
            errors += 1
    if not parts:
        return frame.iloc[0:0].assign(p10=[], p50=[], p90=[], estimate=[], request_id=[]), errors
    return pd.concat(parts), errors


def score_pair(pipeline: ServingPipeline, challenger_dir: Path | None, frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Score the SAME rows with a champion session and a challenger session. Returns the frame of the rows both models
    scored (champion columns ``p10/p50/p90/estimate``, challenger ``ch_*``) and the operational facts of the two sessions.
    Raises ``ChallengerUnavailable``, or ``ValueError`` when no row could be scored by both."""
    with LabSession(pipeline) as champion, open_challenger(pipeline, challenger_dir) as challenger:
        scored_champion, champion_errors = score_rows(champion, frame)
        scored_challenger, challenger_errors = score_rows(challenger, frame)
        facts = {"rows": int(len(frame)), "champion_errors": champion_errors, "challenger_errors": challenger_errors,
                 "champion_latency": champion.latency(), "challenger_latency": challenger.latency(),
                 "champion_health": health(champion.pipeline), "challenger_health": health(challenger.pipeline)}
    both = scored_champion.index.intersection(scored_challenger.index)
    if not len(both):
        raise ValueError("no row could be scored by both the champion and the challenger")
    out = scored_champion.loc[both].drop(columns=["request_id"])
    for name in ("p10", "p50", "p90", "estimate"):
        out[f"ch_{name}"] = scored_challenger.loc[both, name].to_numpy()
    return out.reset_index(drop=True), facts


# ----------------------------------------------------------------------------------------------------- the blocks
def data_drift(reference: pd.DataFrame | None, current: pd.DataFrame, cfg: dict) -> dict:
    """PSI per numeric feature (current vs reference) with the config's alert bands, plus the drift tests as a second
    opinion; the categorical features (wing, department) have no PSI and are judged by their chi-squared test."""
    mon = cfg["monitoring"]
    warn, alert = float(mon["psi_warn"]), float(mon["psi_alert"])
    base = {"thresholds": {"psi_warn": warn, "psi_alert": alert, "bins": int(mon["psi_bins"])},
            "band_rule": f"stable: PSI < {warn:g}; warn: {warn:g} <= PSI < {alert:g}; alert: PSI >= {alert:g}. These bands are "
                         f"convention, not a statistical test; the test columns are the second opinion.",
            "features": [], "max_psi": None, "max_psi_feature": None, "status": "unavailable", "available": False,
            "reason": None, "n_current": int(len(current)), "n_reference": 0 if reference is None else int(len(reference)),
            "psi_alert_features": [], "psi_warn_features": [], "test_flagged_features": []}
    if reference is None or reference.empty:
        return {**base, "reason": "The reference history (data/processed) is not bundled, so nothing can be compared."}
    report = drift_report(reference, current, cfg)
    if report["status"] == "insufficient_data":
        return {**base, "status": "insufficient_data",
                "reason": f"Only {report['n_current']} current rows; at least {report['min_rows']} are needed for a drift check."}
    rows = []
    for name, r in report["features"].items():
        numeric = "psi" in r
        band = r.get("psi_status") if numeric else None
        rows.append({"feature": name, "kind": "numeric" if numeric else "categorical",
                     "psi": r.get("psi"), "band": band, "out_of_range": r.get("out_of_range"),
                     "status": band if numeric else r["status"], "status_basis": "psi" if numeric else "chi2",
                     "test": r["method"], "statistic": r.get("statistic"), "p_value": r.get("p_value"),
                     "p_adjusted": r.get("p_adjusted"), "test_flagged": bool(r["drifted"]), "test_status": r["status"]})
    numeric_rows = [r for r in rows if r["psi"] is not None]
    top = max(numeric_rows, key=lambda r: r["psi"]) if numeric_rows else None
    return {**base, "available": True, "reason": None, "features": rows,
            "max_psi": None if top is None else top["psi"], "max_psi_feature": None if top is None else top["feature"],
            "status": status_for(top["psi"], warn, alert) if top else "insufficient",
            "psi_alert_features": [r["feature"] for r in numeric_rows if r["band"] == "alert"],
            "psi_warn_features": [r["feature"] for r in numeric_rows if r["band"] == "warn"],
            "test_flagged_features": list(report["drifted_features"]), "report": report}


def target_drift(reference_wait: pd.Series | None, actual: pd.Series, cfg: dict) -> dict:
    """PSI of the wait distribution: the run's actual waits against the reference waits (same bands as the features)."""
    mon = cfg["monitoring"]
    warn, alert = float(mon["psi_warn"]), float(mon["psi_alert"])
    base = {"available": False, "reason": None, "psi": None, "status": "unavailable",
            "thresholds": {"psi_warn": warn, "psi_alert": alert, "bins": int(mon["psi_bins"])}}
    if reference_wait is None or reference_wait.dropna().empty:
        return {**base, "reason": "No reference waits are available (the reference history is not bundled)."}
    try:
        result = calculate_psi(reference_wait, actual, bins=int(mon["psi_bins"]))
    except ValueError as error:
        return {**base, "reason": str(error)}
    ref, cur = pd.to_numeric(reference_wait, errors="coerce").dropna(), pd.to_numeric(actual, errors="coerce").dropna()
    return {**base, "available": True, "psi": result["psi"], "status": status_for(result["psi"], warn, alert),
            "out_of_range": result["out_of_range"],
            "reference": {"n": int(ref.size), "mean": _num(ref.mean(), 2), "median": _num(ref.median(), 2)},
            "current": {"n": int(cur.size), "mean": _num(cur.mean(), 2), "median": _num(cur.median(), 2)}}


def new_wing_mask(frame: pd.DataFrame, history: pd.DataFrame | None, known_min: int) -> np.ndarray:
    """True for a row whose wing has fewer than ``known_min`` known rows dated before the row (the panel's definition:
    the frame's own rows plus the ``history`` rows, a row present in both counted once)."""
    dates = pd.to_datetime(frame["date"]).reset_index(drop=True)
    wings = frame["wing"].reset_index(drop=True)
    own = pd.DataFrame({"date": dates.to_numpy(), "grp": wings.to_numpy()})
    known = _earlier_counts(dates, wings, own)
    if history is not None and len(history):
        keep = np.ones(len(history), dtype=bool)
        if "record_id" in history.columns and "record_id" in frame.columns:
            keep = ~history["record_id"].isin(set(frame["record_id"])).to_numpy()
        past = pd.DataFrame({"date": pd.to_datetime(history["date"]).to_numpy()[keep], "grp": history["wing"].to_numpy()[keep]})
        known = known + _earlier_counts(dates, wings, past)
    return known < known_min


def _segment(group: str, name: str, label: str, mask: np.ndarray, error: np.ndarray, overall: float, ratio: float,
             min_n: int) -> dict:
    n = int(mask.sum())
    mae = float(np.abs(error[mask]).mean()) if n else None
    enough = n >= min_n
    return {"group": group, "name": name, "label": label, "n": n, "mae": mae,
            "bias": float(error[mask].mean()) if n else None,
            "ratio": None if mae is None or overall == 0 else mae / overall,
            "enough": enough, "flagged": bool(enough and mae is not None and mae > ratio * overall)}


def concept_drift(frame: pd.DataFrame, *, median_queue: float, is_new: np.ndarray, lab_cfg: dict, point: np.ndarray) -> dict:
    """Error (n, MAE, bias = predicted - actual) per segment. ``worst_segment`` is ALWAYS reported: the segment with the
    highest MAE among those with at least ``limits.segment_min_n`` rows, even when the overall numbers look fine. A segment
    is flagged when it has that many rows and its MAE is MORE than ``monitor.segment_flag_ratio`` times the overall MAE."""
    mon, min_n = lab_cfg["monitor"], int(lab_cfg["limits"]["segment_min_n"])
    ratio, known_min = float(mon["segment_flag_ratio"]), int(lab_cfg["history"]["known_min_outcomes"])
    actual = frame["actual"].to_numpy(dtype=float)
    error = point - actual
    overall = float(np.abs(error).mean()) if len(error) else 0.0
    queue = frame["patients_ahead"].to_numpy(dtype=float)
    weekend = pd.to_datetime(frame["date"]).dt.dayofweek.isin(mon["weekend_days"]).to_numpy()
    department = frame["department"].to_numpy()
    specs = [("history", "new_wing", f"New wing (fewer than {known_min} outcomes known)", is_new),
             ("history", "known_wing", "Known wing", ~is_new),
             ("queue", "small_queue", f"Small queue (up to {median_queue:g} patients ahead)", queue <= median_queue),
             ("queue", "large_queue", f"Large queue (more than {median_queue:g} patients ahead)", queue > median_queue),
             ("calendar", "weekday", "Weekday", ~weekend), ("calendar", "weekend", "Weekend", weekend)]
    specs += [("department", str(d), f"Department: {d}", department == d) for d in sorted(set(department))]
    segments = [_segment(g, n, label, mask, error, overall, ratio, min_n) for g, n, label, mask in specs]
    ranked = [s for s in segments if s["enough"] and s["mae"] is not None]
    worst = max(ranked, key=lambda s: s["mae"]) if ranked else None      # max keeps the first of equal values
    return {"overall": {"n": int(len(error)), "mae": overall, "bias": float(error.mean()) if len(error) else None},
            "segments": segments, "worst_segment": worst,
            "worst_note": (f"{worst['label']}: MAE {worst['mae']:.2f} min over {worst['n']} rows."
                           if worst else f"No segment has {min_n} or more rows, so no worst segment can be named."),
            "flagged": [s["label"] for s in segments if s["flagged"]],
            "flag_rule": f"A segment is flagged when it has at least {min_n} rows and its MAE is more than {ratio:g} times the "
                         f"overall MAE ({overall * ratio:.2f} min here). The worst segment is shown even when nothing is flagged.",
            "flag_ratio": ratio, "min_n": min_n, "queue_split_median": median_queue,
            "queue_rule": "Small queue = at or below the median patients ahead of the reference; large queue = above it.",
            "weekend_rule": "Saturday and Sunday are the weekend."}


def performance(actual: np.ndarray, point: np.ndarray, dates, cfg: dict) -> dict:
    """MAE of the champion with a 95% day-block bootstrap interval (``significance.day_block_bootstrap``)."""
    boot = cfg["evaluation"]["bootstrap"]
    error = point - actual
    result = significance.day_block_bootstrap(np.abs(error), dates, block_days=boot["block_days"], reps=boot["reps"],
                                              seed=boot["seed"])
    return {"n": int(len(actual)), "mae": result["mean"], "ci_low": result["ci_low"], "ci_high": result["ci_high"],
            "n_days": result["n_days"], "block_days": boot["block_days"], "reps": boot["reps"],
            "median_abs_error": float(np.median(np.abs(error))), "bias": float(error.mean()),
            "ci_note": f"95% interval from resampling whole days in blocks of {boot['block_days']} ({boot['reps']} resamples); "
                       f"rows of one day share the queue and the roster, so they are not independent."}


def _pooled(actual: np.ndarray, point: np.ndarray, low: np.ndarray, high: np.ndarray, wing: np.ndarray,
            department: np.ndarray, margin: float) -> dict:
    """The pooled metrics ``evaluate_promotion`` reads (the shape of ``BacktestReport.pooled``)."""
    abs_error = np.abs(point - actual)
    both = np.isfinite(low) & np.isfinite(high)
    return {"n": int(len(actual)), "mae": float(abs_error.mean()), "bias": float((point - actual).mean()),
            "underestimation_rate": float(np.mean(point < actual - margin)),
            "coverage": float(np.mean((actual >= low) & (actual <= high))) if both.all() and len(actual) else None,
            "wing_mae": {str(w): float(abs_error[wing == w].mean()) for w in sorted(set(wing))},
            "department_mae": {str(d): float(abs_error[department == d].mean()) for d in sorted(set(department))}}


def _point(frame: pd.DataFrame, prefix: str) -> np.ndarray:
    """The number a patient sees: ``estimate``, or the median when there is no estimate (``significance.point_forecast``)."""
    rows = pd.DataFrame({"estimate": frame[f"{prefix}estimate"], "p50": frame[f"{prefix}p50"]})
    return significance.point_forecast(rows).to_numpy(dtype=float)


def gate_rule(cfg: dict) -> dict:
    """The written promotion rule and the thresholds it quotes, taken from ``cfg['gates']``."""
    g, boot = cfg["gates"], cfg["evaluation"]["bootstrap"]
    margin, (low, high) = cfg["evaluation"]["underestimate_margin_min"], g["coverage_band"]
    text = (f"The challenger replaces the champion only if ALL of these hold: (1) its MAE is at least "
            f"{g['min_mae_improvement']:.0%} lower than the champion's; (2) no wing and no department gets more than "
            f"{g['max_group_regression']:.0%} worse in MAE; (3) its share of patients told {margin:g}+ minutes too short grows by "
            f"at most {g['max_underestimation_regression'] * 100:g} percentage points; (4) the coverage of its 80% range is "
            f"between {low:.0%} and {high:.0%}; (5) the {boot['block_days']}-day-block bootstrap 95% interval of the MAE "
            f"difference says BETTER, or no detectable difference with the point difference not above zero. Otherwise: KEEP the champion.")
    return {"text": text, "thresholds": {**g, "underestimate_margin_min": margin, "bootstrap": dict(boot)}}


def retrain_rule(cfg: dict) -> str:
    r = cfg["retraining"]
    return (f"Retrain when {r['psi_alert_features']} or more feature(s) are flagged by the drift tests, or when live coverage "
            f"is below {r['min_coverage']:.0%} over at least {r['min_feedback']} outcomes (the run's rows stand in for live outcomes).")


def _live(actual: np.ndarray, point: np.ndarray, low: np.ndarray, high: np.ndarray, wing: np.ndarray, cfg: dict) -> dict:
    """A small dict in the shape of ``live_monitor.live_metrics``, built from this run's champion rows."""
    margin = cfg["evaluation"]["underestimate_margin_min"]
    n = int(len(actual))
    inside = (actual >= low) & (actual <= high)
    coverage = float(np.mean(inside)) if n else None
    out = {"n_predictions": n, "n_feedback": n, "min_feedback_for_metrics": cfg["serving"]["min_feedback_for_metrics"],
           "mae": float(np.abs(point - actual).mean()), "bias": float((point - actual).mean()), "coverage": coverage,
           "mean_range_width_min": float(np.mean(high - low)), "underestimation_rate": float(np.mean(point < actual - margin)),
           "wing_mae": {str(w): float(np.abs(point - actual)[wing == w].mean()) for w in sorted(set(wing))}}
    out["status"] = ("coverage_alert" if coverage is not None and coverage < cfg["retraining"]["min_coverage"] else "ok")
    return out


def champion_challenger(frame: pd.DataFrame, cfg: dict, *, drift: dict | None, versions: dict, run_id: str | None,
                        clock=None) -> dict:
    """Challenger vs champion on the same rows: ``significance.compare`` (challenger first, so BETTER means the challenger
    is better, the way ``evaluate_promotion`` reads it), the promotion gates, the retrain policy and the decision record."""
    actual = frame["actual"].to_numpy(dtype=float)
    champ, chall = _point(frame, ""), _point(frame, "ch_")
    wing, department = frame["wing"].to_numpy(), frame["department"].to_numpy()
    margin = cfg["evaluation"]["underestimate_margin_min"]
    champion_pooled = _pooled(actual, champ, frame["p10"].to_numpy(dtype=float), frame["p90"].to_numpy(dtype=float),
                              wing, department, margin)
    challenger_pooled = _pooled(actual, chall, frame["ch_p10"].to_numpy(dtype=float), frame["ch_p90"].to_numpy(dtype=float),
                                wing, department, margin)
    sig = significance.compare(chall, champ, actual, frame["date"].to_numpy(), cfg)
    gate = evaluate_promotion(challenger_pooled, champion_pooled, cfg, check_coverage=True, significance=sig,
                              require_significance=True)
    decision = "promote" if gate.promote else "keep"
    live = _live(actual, champ, frame["p10"].to_numpy(dtype=float), frame["p90"].to_numpy(dtype=float), wing, cfg)
    retrain = should_retrain(drift, live, cfg)
    rule = gate_rule(cfg)
    record = {"run_id": run_id, "versions": dict(versions), "rule": rule["text"], "decision": decision}
    if clock is not None:
        record["timestamp"] = clock().isoformat()
    return {"decision": decision, "rule": rule["text"], "thresholds": rule["thresholds"],
            "champion": champion_pooled, "challenger": challenger_pooled,
            "significance": {**sig, "orientation": "a = challenger, b = champion: a negative difference means the challenger "
                                                   "has the smaller error."},
            "gate": {"promote": gate.promote, "checks": gate.checks, "reasons": gate.reasons},
            "retrain": {**retrain.as_dict(), "rule": retrain_rule(cfg)}, "live": live, "decision_record": record,
            "versions": dict(versions)}


# --------------------------------------------------------------------------------------------------- operations
def health(pipeline: ServingPipeline) -> dict:
    """``{ready, status, model_version, database}`` of a pipeline: not ready (status 'unavailable', no version) when the
    model could not be loaded."""
    loaded = pipeline.loaded
    return {"ready": bool(pipeline.ready), "status": pipeline.status,
            "model_version": loaded.manifest.version if loaded else None, "database": pipeline.database_status()}


def operational(facts: dict | None, serving_health: dict, note: str | None = None) -> dict:
    """Latency, error rate and health. ``facts`` (from ``score_pair``) is None for the real source, which scores nothing."""
    if facts is None:
        return {"scored": False, "latency": None, "challenger_latency": None, "error_rate": None, "errors": None,
                "rows_attempted": None, "challenger_error_rate": None, "health": serving_health, "challenger_health": None,
                "note": note or "Nothing was scored in this run, so latency and error rate were not measured. Health is that "
                               "of the serving pipeline."}
    rows = max(1, facts["rows"])
    return {"scored": True, "latency": facts["champion_latency"], "challenger_latency": facts["challenger_latency"],
            "error_rate": facts["champion_errors"] / rows, "errors": facts["champion_errors"], "rows_attempted": facts["rows"],
            "challenger_error_rate": facts["challenger_errors"] / rows, "challenger_errors": facts["challenger_errors"],
            "health": facts["champion_health"], "challenger_health": facts["challenger_health"],
            "note": note or "Timing and errors of the isolated lab sessions, one prediction per row (error rate = rows whose "
                            "prediction raised / rows)."}


# ------------------------------------------------------------------------------------------------------- verdict
def _pct(value: float) -> str:
    return f"{abs(value):.1%}"


def verdict(cc: dict, perf: dict, concept: dict, drift: dict, target: dict) -> dict:
    """KEEP / PROMOTE, why, and what to watch, written from the numbers of the other blocks only."""
    keep = cc["decision"] == "keep"
    champ_mae, chall_mae = cc["champion"]["mae"], cc["challenger"]["mae"]
    gain = (champ_mae - chall_mae) / champ_mae if champ_mae else 0.0
    sig = cc["significance"]
    direction = "lower" if gain >= 0 else "higher"
    why = [f"The challenger's MAE is {chall_mae:.2f} min against the champion's {champ_mae:.2f} min "
           f"({_pct(gain)} {direction}); the difference is {sig['delta']:+.2f} min with a 95% interval of "
           f"[{sig['ci_low']:+.2f}, {sig['ci_high']:+.2f}] ({sig['verdict']})."]
    failed = [CHECK_TEXT.get(name, name) for name, ok in cc["gate"]["checks"].items() if not ok]
    if keep:
        why.append(f"The promotion rule is not met ({len(failed)} of {len(cc['gate']['checks'])} checks failed): "
                   + "; ".join(failed) + ".")
    else:
        why.append(f"It passes all {len(cc['gate']['checks'])} promotion checks.")
    watch: list[str] = []
    worst = concept["worst_segment"]
    if worst is None:
        watch.append(concept["worst_note"])
    else:
        flag = "flagged" if worst["flagged"] else "not flagged"
        ratio = "" if worst["ratio"] is None else f", {worst['ratio']:.1f}x the overall MAE"
        watch.append(f"Worst segment: {worst['label']} with MAE {worst['mae']:.2f} min over {worst['n']} rows{ratio} ({flag}).")
    if concept["flagged"]:
        watch.append("Segments above the flag line: " + "; ".join(concept["flagged"]) + ".")
    if drift["available"]:
        if drift["psi_alert_features"]:
            watch.append(f"Data drift alert (PSI >= {drift['thresholds']['psi_alert']:g}) on: {', '.join(drift['psi_alert_features'])}.")
        elif drift["psi_warn_features"]:
            watch.append(f"Data drift warning (PSI >= {drift['thresholds']['psi_warn']:g}) on: {', '.join(drift['psi_warn_features'])}.")
        if drift["test_flagged_features"]:
            watch.append(f"The drift tests flag: {', '.join(drift['test_flagged_features'])}.")
    else:
        watch.append(f"Data drift was not checked: {drift['reason']}")
    if target["available"] and target["status"] != "stable":
        watch.append(f"The wait distribution moved (PSI {target['psi']:.2f}, {target['status']}).")
    retrain = cc["retrain"]
    watch.append("Retrain: " + ("recommended (" + "; ".join(retrain["reasons"]) + ")." if retrain["retrain"]
                               else "not triggered by the retrain policy."))
    headline = "PROMOTE the challenger" if not keep else "KEEP the champion"
    return {"decision": cc["decision"], "headline": headline, "why": why, "watch": watch,
            "text": f"{headline}. {' '.join(why)} What to watch: {' '.join(watch)}"}


# ------------------------------------------------------------------------------------------------------- assemble
def build_monitor(frame: pd.DataFrame, *, cfg: dict, lab_cfg: dict | None = None, reference: pd.DataFrame | None,
                  history: pd.DataFrame | None, facts: dict | None, serving_health: dict, versions: dict,
                  run_id: str | None = None, clock=None, source: str = "real", notes: list[str] | None = None) -> dict:
    """The monitor block of one run from a monitored frame (see the module docstring).

    ``reference``: the early-month rows used for drift and the queue median (None when not bundled).
    ``history``: rows used only to decide which wing is new (None for synthetic frames: their own rows are the history).
    ``facts``: from ``score_pair`` (None when nothing was scored). ``clock``: optional callable returning a datetime; the
    decision record has a timestamp only when it is given, so the default output is deterministic."""
    lab_cfg = lab_cfg or load_lab_config()
    missing = [c for c in ("actual", "estimate", "p50", "p10", "p90", *CHALLENGER_COLUMNS, "date", "wing", "department",
                           "patients_ahead") if c not in frame.columns]
    if missing:
        raise ValueError(f"the monitored frame is missing column(s): {', '.join(missing)}")
    frame = frame.reset_index(drop=True)
    actual = frame["actual"].to_numpy(dtype=float)
    champ = _point(frame, "")
    drift_current = frame
    drift_block = data_drift(reference, drift_current, cfg)
    drift_for_policy = drift_block["report"] if drift_block["available"] else None
    target = target_drift(reference["wait_min"] if reference is not None and TARGET in reference.columns else None,
                          frame["actual"], cfg)
    ref_queue = reference["patients_ahead"] if reference is not None and "patients_ahead" in reference.columns else None
    median_queue = float(ref_queue.median()) if ref_queue is not None and len(ref_queue) else float(frame["patients_ahead"].median())
    concept = concept_drift(frame, median_queue=median_queue, lab_cfg=lab_cfg, point=champ,
                            is_new=new_wing_mask(frame, history, int(lab_cfg["history"]["known_min_outcomes"])))
    if ref_queue is None or not len(ref_queue):
        concept["queue_rule"] += " No reference history is bundled, so the median of this run's own queue is used."
    perf = performance(actual, champ, frame["date"].to_numpy(), cfg)
    cc = champion_challenger(frame, cfg, drift=drift_for_policy, versions=versions, run_id=run_id, clock=clock)
    drift_public = {k: v for k, v in drift_block.items() if k != "report"}
    ops = operational(facts, serving_health)
    block = {"source": source, "n": int(len(frame)), "notes": list(notes or []),
             "reference": {"months": list(lab_cfg["monitor"]["reference_months"]), "n": drift_block["n_reference"],
                           "available": reference is not None and len(reference) > 0},
             "data_drift": drift_public, "target_drift": target, "concept_drift": concept, "performance": perf,
             "champion_challenger": cc, "operational": ops,
             "verdict": verdict(cc, perf, concept, drift_block, target)}
    return clean(block)
